"""Phase 9.5D / 10.1: Uncovered Vocal & Vocalization Reconciler and CTC+ASR Mondegreen Auditor.

Closes two orthogonal transcript-fidelity defects while upholding strict domain decoupling
(`AGENTS.md` §1, §4):

1. **Decoupled Uncovered Lexical & Foreground-Lead Vocable Reconciliation
   (`reconcile_uncovered_foreground_lead_vocals`):**
   - **Lexical Path (`kind="lexical_asr"`):** Scans uncovered gaps `>= 0.70 s` (including song-initial
     and song-final spans), removes chunks already matched to existing lyrics by global DP-LCS,
     enforces a repeat-chorus-aware partial-line spillover guard and misaligned-line sandwich guard,
     and verifies vocal + singing-calibrated `Wav2Vec2 CTC` word/span posteriors. Never falls through
     to vocable insertion when lexical verification rejects a candidate.
   - **Vocable Path (`kind="lead_vocalization"`):** Scans conservative `>= 2.4 s` (`>= 3.20 s` raw)
     interior foreground-lead gaps (`lead - backing >= +5.0 dB`, voiced `f0_confidence >= 0.80`) that
     have zero consonant-bearing lexical ASR chunks. Splits multi-phrase islands at genuine energy +
     voicing breath troughs, snaps pulse onsets to phonation attacks, detects legato/re-articulated
     note transitions (`note_step_st`, `f0_midi`, `lead_db` valleys, `onset_strength`,
     `word_changepoint_score`), and releases each pulse at peak-relative `lead_db` / voicing decay
     with exact `+/- 12 dB` constant stem-gain invariance.

2. **Song-Agnostic CTC+ASR Lyric Discrepancy & Mondegreen Auditor
   (`audit_lyric_discrepancies_with_asr_ctc`):**
   Aligns `cohere_verbatim_asr_10ms` chunks to timed `Line` objects, isolates interior-anchored
   1-to-2 token discrepancies, filters homophones/contractions/vocables/coda reductions, scores
   length-unbiased `Wav2Vec2 CTC` log-likelihood ratios (`context_ctc_llr` + `subspan_ctc_llr` +
   distinctive-character posterior margin), and emits `LyricDiscrepancySuggestion` records with
   domain-decoupled editorial/metadata re-wrapping for opt-in `auto_repair`.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

from deepcuts.coarse_phrase import (
    _ctc_span_score_for_chars,
    compute_ctc_span_character_posterior,
    compute_word_synchronous_ctc_posterior,
)
from deepcuts.evals import _is_lead_globally_gutted
from deepcuts.intra_phrase_fusion import _ascii_alpha_key
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    match_deterministic_exact_lcs_pairs,
    match_unambiguous_lcs_pairs,
    normalize_transcript_token,
    sanitize_free_transcript_chunks,
)
from deepcuts.stages.align.matching import is_nonlexical_word

_SHORT_SCAT_SYLLABLES = frozenset({"do", "da", "la", "na", "ba", "pa", "du", "de", "dum", "bum"})
_WEAK_SINGLE_FUNC_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "or",
        "and",
        "but",
        "so",
        "if",
        "as",
        "is",
        "it",
        "its",
        "it's",
        "im",
        "i'm",
        "i",
        "you",
        "we",
        "he",
        "she",
        "me",
        "my",
        "do",
        "um",
        "uh",
        "cause",
        "'cause",
    }
)

# General English homophone, contraction, and colloquial orthographic equivalence classes
_STYLE_EQUIV_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"your", "you're", "youre"}),
    frozenset({"its", "it's"}),
    frozenset({"there", "their", "they're", "theyre", "they"}),
    frozenset({"to", "too", "two"}),
    frozenset({"no", "know"}),
    frozenset({"here", "hear"}),
    frozenset({"where", "wear", "were", "we're"}),
    frozenset({"cause", "'cause", "because", "cuz", "'cuz", "cos", "'cos"}),
    frozenset({"gonna", "going to"}),
    frozenset({"wanna", "want to"}),
    frozenset({"gotta", "got to"}),
    frozenset({"gotchu", "gotcha", "got you"}),
    frozenset({"lemme", "let me"}),
    frozenset({"gimme", "give me"}),
    frozenset({"ima", "i'ma", "i'm gonna", "imma"}),
    frozenset({"tryna", "trying to", "try a"}),
    frozenset({"kinda", "kind of"}),
    frozenset({"sorta", "sort of"}),
    frozenset({"outta", "out of"}),
    frozenset({"ya", "you", "yah"}),
    frozenset({"y'all", "ya'll", "yall", "you all"}),
    frozenset({"ain't", "aint"}),
    frozenset({"til", "'til", "until", "till"}),
    frozenset({"em", "'em", "them"}),
    frozenset({"will", "would"}),
    frozenset({"the", "a"}),
    frozenset({"this", "the", "that"}),
    frozenset({"for", "to", "of", "in", "on"}),
    frozenset({"my", "your", "our"}),
    frozenset({"nothin", "nothin'", "nothing"}),
    frozenset({"somethin", "somethin'", "something"}),
    frozenset({"darlin", "darlin'", "darling"}),
    frozenset({"comin", "comin'", "coming"}),
    frozenset({"doin", "doin'", "doing"}),
    frozenset({"talkin", "talkin'", "talking"}),
    frozenset({"walkin", "walkin'", "walking"}),
    frozenset({"runnin", "runnin'", "running"}),
    frozenset({"livin", "livin'", "living", "live in"}),
)

_FINITE_BARE_VERBS_AFTER_I = frozenset(
    {
        "know",
        "think",
        "want",
        "need",
        "love",
        "hate",
        "feel",
        "see",
        "hear",
        "hope",
        "wish",
        "believe",
        "remember",
        "understand",
        "mean",
        "guess",
        "swear",
        "promise",
        "wonder",
    }
)

_LEADING_WRAP_CHARS = "(\"'[{“‘«„"
_TRAILING_WRAP_CHARS = ")\"']}”’».,!?;:"


@dataclass(frozen=True)
class ReconciledVocalLineInfo:
    """Audit record for one recovered uncovered vocal line."""

    start_s: float
    end_s: float
    text: str
    kind: str  # "lexical_asr" | "lead_vocalization"
    lead_minus_backing_db: float
    mean_f0_confidence: float
    pulse_count: int


@dataclass(frozen=True)
class VocalReconciliationResult:
    """Output of `reconcile_uncovered_foreground_lead_vocals`."""

    lines: list[Line]
    inserted_lines: tuple[ReconciledVocalLineInfo, ...]


@dataclass(frozen=True)
class LyricDiscrepancySuggestion:
    """Audit record for a localized 1-to-2 token lyric discrepancy backed by ASR + Wav2Vec2 CTC."""

    line_index: int
    word_start_index: int
    word_end_index: int
    start_s: float
    end_s: float
    lrc_text: str
    asr_text: str
    ctc_llr: float
    context_ctc_llr: float
    subspan_ctc_llr: float
    lrc_unique_char_peak: float
    asr_unique_char_peak: float
    confidence_tier: str  # "auto_repair" | "review_only"
    applied: bool


@dataclass(frozen=True)
class LyricDiscrepancyAuditResult:
    """Output of `audit_lyric_discrepancies_with_asr_ctc`."""

    lines: list[Line]
    suggestions: tuple[LyricDiscrepancySuggestion, ...]
    repaired_count: int


def _norm_words(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()


def _latin_alpha_key(text: str) -> str:
    """NFKD-strip combining diacritics (`'café'` -> `'cafe'`) before `_ascii_alpha_key`."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _ascii_alpha_key(stripped)


def _sanitize_db_f32(arr: Any) -> np.ndarray:
    """Sanitize dB arrays so silent `-inf` / `NaN` stem frames never yield `NaN` or `+inf`."""
    return np.clip(
        np.nan_to_num(
            np.asarray(arr, dtype=np.float32),
            nan=-100.0,
            neginf=-100.0,
            posinf=20.0,
        ),
        -140.0,
        60.0,
    )


def _safe_finite_float(
    val: Any,
    default: float,
    *,
    lo: float = -1e9,
    hi: float = 1e9,
) -> float:
    """Return a finite clamped `float`, falling back to `default` on `None`, `bool`, `NaN`, or `Inf`."""
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(fv):
        return float(default)
    return float(min(hi, max(lo, fv)))


def _sanitize_aux_f32(
    raw_arr: Any,
    nf: int,
    *,
    default: float = 0.0,
    lo: float = -1e6,
    hi: float = 1e6,
) -> np.ndarray:
    """Pad/truncate auxiliary `profile` array to `nf` and sanitize `NaN` / `+/-Inf` entries."""
    if nf <= 0:
        return np.zeros(0, dtype=np.float32)
    if raw_arr is None:
        return np.full(nf, default, dtype=np.float32)
    a = np.asarray(raw_arr, dtype=np.float32).ravel()
    if a.size == 0:
        return np.full(nf, default, dtype=np.float32)
    a = np.clip(
        np.nan_to_num(a, nan=default, neginf=lo, posinf=hi),
        lo,
        hi,
    ).astype(np.float32, copy=False)
    if len(a) < nf:
        return np.pad(a, (0, nf - len(a)), constant_values=np.float32(default))
    if len(a) > nf:
        return a[:nf]
    return a


def _sanitize_ctc_map(
    ctc_map: dict[str, Any] | None,
    target_nf: int | None = None,
) -> dict[str, list[float]] | None:
    """Sanitize `ctc_char_log_posteriors` against `NaN`, `+Inf`/`+100.0`, `None`, and ragged/short columns."""
    if not isinstance(ctc_map, dict) or not ctc_map:
        return None
    col_lens = [len(v) for v in ctc_map.values() if v is not None]
    max_col = max(col_lens, default=0)
    n_target = int(target_nf) if (target_nf is not None and int(target_nf) > 0) else max_col
    if n_target <= 0:
        return None

    # Fast path when every column already has exact length `n_target`, finite entries, and `<= 0.0` log-probs
    all_clean = True
    for v in ctc_map.values():
        if v is None or len(v) != n_target:
            all_clean = False
            break
        arr_chk = np.asarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr_chk))) or (
            arr_chk.size > 0 and float(np.max(arr_chk)) > 0.0
        ):
            all_clean = False
            break
    if all_clean:
        return ctc_map  # type: ignore[return-value]

    out: dict[str, list[float]] = {}
    for k, v in ctc_map.items():
        pad_val = 0.0 if k == "_" else -20.0
        if v is None:
            out[str(k)] = [pad_val] * n_target
            continue
        arr = np.asarray(v, dtype=np.float32).ravel()
        if arr.size == 0:
            out[str(k)] = [pad_val] * n_target
            continue
        clean = np.clip(
            np.nan_to_num(arr, nan=pad_val, neginf=-40.0, posinf=0.0),
            -40.0,
            0.0,
        )
        if len(clean) < n_target:
            clean = np.pad(clean, (0, n_target - len(clean)), constant_values=np.float32(pad_val))
        elif len(clean) > n_target:
            clean = clean[:n_target]
        out[str(k)] = clean.tolist()
    return out


def _normalize_reconciler_token(text: str) -> str:
    """Domain-decoupled token key stripping ASCII & Unicode editorial wrappers (curly quotes,
    guillemets, parens, terminal punctuation) while preserving internal apostrophes.
    """
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    norm = unicodedata.normalize("NFKC", no_marks).strip().lower()
    for q in ("\u2019", "\u2018", "\u02bc", "\uff07"):
        norm = norm.replace(q, "'")
    for dq in ("\u201c", "\u201d", "\u201e", "\u201f", "\u00ab", "\u00bb", "\uff02"):
        norm = norm.replace(dq, '"')
    i = 0
    j = len(norm)
    while i < j and not norm[i].isalnum():
        i += 1
    while j > i and not norm[j - 1].isalnum():
        j -= 1
    return normalize_transcript_token(norm[i:j])


def _unicode_discrepancy_token_key(text: str) -> str:
    """Domain-decoupled lowercase token key preserving internal apostrophes and base accented
    Latin letters while stripping all editorial punctuation and parentheses (`'(salad,)'` ->
    `'salad'`, `\"(it's,)\"` -> `\"it's\"`, `'“(café,)”'` -> `'cafe'`).
    """
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    norm = unicodedata.normalize("NFKC", no_marks).strip().lower()
    for q in ("\u2019", "\u2018", "\u02bc", "\uff07"):
        norm = norm.replace(q, "'")
    # Strip any non-alphanumeric leading/trailing wrapper punctuation (parens, quotes, commas, etc.)
    i = 0
    j = len(norm)
    while i < j and not norm[i].isalnum():
        # Preserve leading apostrophe only on known colloquialisms like 'cause / 'til / 'em
        if norm[i] == "'" and norm[i + 1 : i + 3] in ("ca", "cu", "co", "ti", "em"):
            break
        i += 1
    while j > i and not norm[j - 1].isalnum():
        j -= 1
    return norm[i:j]


def _resample_stem_to_profile(
    stem_db: np.ndarray,
    stem_fs: float,
    n_prof: int,
    prof_fs: float,
) -> np.ndarray:
    """Project `stem_db` onto the 20 ms `TrackAcousticProfile` frame grid."""
    if len(stem_db) == 0:
        return np.full(n_prof, -100.0, dtype=np.float32)
    if abs(stem_fs - prof_fs) <= 1e-6 and len(stem_db) >= n_prof:
        return stem_db[:n_prof].astype(np.float32, copy=False)
    t_prof = np.arange(n_prof, dtype=np.float64) * prof_fs
    idx = np.clip(np.round(t_prof / max(1e-6, stem_fs)).astype(np.int64), 0, len(stem_db) - 1)
    return stem_db[idx].astype(np.float32, copy=False)


def _verify_lexical_chunks_ctc(
    chunks: list[dict[str, Any]],
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    *,
    is_single_word: bool = False,
    is_gutted_stem: bool = False,
) -> bool:
    """Singing-calibrated `Wav2Vec2 CTC` lexical verification using exact Graves `2M + 1` word
    and span posteriors rather than brittle speech-CTC per-consonant frame spikes.
    """
    if not chunks or not ctc_map or frame_s <= 0.0:
        return False
    words = [
        Word(
            text=str(ch.get("text", "")).strip(),
            start=float(ch.get("start", 0.0)),
            end=max(float(ch.get("start", 0.0)) + 0.06, float(ch.get("end", 0.0))),
        )
        for ch in chunks
        if str(ch.get("text", "")).strip()
    ]
    if not words:
        return False
    cand_line = Line(words=words)
    w_ctc = compute_word_synchronous_ctc_posterior(cand_line, ctc_map, frame_s)
    s_ctc = compute_ctc_span_character_posterior(cand_line, ctc_map, frame_s)
    min_w = 0.50 if is_single_word else (0.30 if is_gutted_stem else 0.24)
    min_s = 0.38 if is_single_word else (0.26 if is_gutted_stem else 0.21)
    if w_ctc is None or s_ctc is None:
        return False
    return bool(w_ctc >= min_w and s_ctc >= min_s)


def _split_island_at_breath_troughs(
    eff_db: np.ndarray,
    vo: np.ndarray,
    frame_s: float,
    i0: int,
    i1: int,
    *,
    loud_floor_db: float,
    breath_floor_db: float | None = None,
    lead_db: np.ndarray | None = None,
    fconf: np.ndarray | None = None,
    off_rel: np.ndarray | None = None,
    max_phrase_s: float = 7.6,
) -> list[tuple[int, int]]:
    """Split an uncovered vocal island `[i0, i1)` into breath-bounded sung phrases.

    Requires genuine energy drop (`eff_db` near `loud_floor_db` or peak-relative `lead_db` drop)
    coincident with voicing/release cues so flat sustained shoegaze vowels are never torn in half
    during transient `SwiftF0` confidence dips. Strictly `+/- 12 dB` stem-gain invariant.
    """
    min_seg_f = max(4, int(round(0.85 / frame_s)))
    if i1 - i0 < min_seg_f:
        return []

    eff_db = _sanitize_db_f32(eff_db)
    b_fl = float(loud_floor_db - 7.5) if breath_floor_db is None else float(breath_floor_db)
    l_track = _sanitize_db_f32(lead_db) if (lead_db is not None and len(lead_db) >= i1) else eff_db
    fc_track = fconf if (fconf is not None and len(fconf) >= i1) else (vo > 0.0).astype(np.float32)
    off_track = off_rel if (off_rel is not None and len(off_rel) >= i1) else np.zeros_like(eff_db)

    p85_lead = float(np.percentile(l_track[i0:i1], 85))
    energy_low = (eff_db[i0:i1] < loud_floor_db + 1.8) | (l_track[i0:i1] < p85_lead - 8.5)
    breath_mask = energy_low & (
        (vo[i0:i1] <= 0.0)
        | (fc_track[i0:i1] < 0.58)
        | (off_track[i0:i1] >= 0.90)
        | (eff_db[i0:i1] < b_fl + 2.5)
    )

    min_dip_f = max(2, int(round(0.08 / frame_s)))
    cuts: list[tuple[int, int]] = []
    in_dip = False
    d0 = 0
    for k, is_d in enumerate(list(breath_mask) + [False]):
        if is_d and not in_dip:
            in_dip = True
            d0 = k
        elif not is_d and in_dip:
            in_dip = False
            if (k - d0) >= min_dip_f:
                cuts.append((i0 + d0, i0 + k))

    raw_segs: list[tuple[int, int]] = []
    cur = i0
    for c_a, c_b in cuts:
        if c_a - cur >= min_seg_f:
            raw_segs.append((cur, c_a))
            cur = c_b
        elif cur == i0:
            cur = c_b
    if i1 - cur >= min_seg_f:
        raw_segs.append((cur, i1))
    if not raw_segs:
        raw_segs = [(i0, i1)]

    # Trim leading/trailing unvoiced inhale/breath tails (vo <= 0) off each segment while
    # retaining raw `[c_a, c_b)` energy-trough boundaries for exact catch-breath duration measurement
    trimmed_segs: list[tuple[int, int, int, int]] = []
    for raw_sa, raw_sb in raw_segs:
        sa, sb = raw_sa, raw_sb
        while sa < sb and vo[sa] <= 0.0:
            sa += 1
        while sb > sa and vo[sb - 1] <= 0.0:
            sb -= 1
        if (sb - sa) >= min_seg_f:
            trimmed_segs.append((sa, sb, raw_sa, raw_sb))
    if not trimmed_segs:
        return []

    # Group at most ONE short trailing cadential pulse (< 1.30s) onto an established (>= 1.35s)
    # phrase across a quick catch-breath (<= 0.55s) so 3-pulse cadences ("Ah, ah, <breath> ah")
    # form 1 musical line without chain-merging staccato bars into a mega-line
    merged_segs: list[tuple[int, int]] = []
    merged_raw_ends: list[int] = []
    has_merged_tail: list[bool] = []
    for seg_a, seg_b, raw_sa, raw_sb in trimmed_segs:
        seg_dur = (seg_b - seg_a) * frame_s
        breath_gap_s = (raw_sa - merged_raw_ends[-1]) * frame_s if merged_segs else 0.0
        if (
            merged_segs
            and not has_merged_tail[-1]
            and (merged_segs[-1][1] - merged_segs[-1][0]) * frame_s >= 1.35
            and seg_dur < 1.30
            and breath_gap_s <= 0.55
            and (seg_b - merged_segs[-1][0]) * frame_s <= max_phrase_s
        ):
            merged_segs[-1] = (merged_segs[-1][0], seg_b)
            merged_raw_ends[-1] = raw_sb
            has_merged_tail[-1] = True
        else:
            merged_segs.append((seg_a, seg_b))
            merged_raw_ends.append(raw_sb)
            has_merged_tail.append(False)

    phrases: list[tuple[int, int]] = []
    max_f = int(round(max_phrase_s / frame_s))
    margin_f = int(round(1.30 / frame_s))
    queue = list(merged_segs)
    while queue:
        sa, sb = queue.pop(0)
        if (sb - sa) <= max_f or (sb - sa) < 2 * margin_f + 4:
            phrases.append((sa, sb))
            continue
        p80_seg = float(np.percentile(l_track[sa:sb], 80))
        sub_l = l_track[sa + margin_f : sb - margin_f]
        sub_v = vo[sa + margin_f : sb - margin_f] > 0
        score = sub_l + 3.0 * sub_v
        rel_min = int(np.argmin(score))
        if float(sub_l[rel_min]) > p80_seg - 5.0:
            # Flat sustained note — never slice an active held vowel in half
            phrases.append((sa, sb))
            continue
        mid = sa + margin_f + rel_min
        pad = max(1, int(round(0.06 / frame_s)))
        left_end = max(sa + min_seg_f, mid - pad)
        right_start = min(sb - min_seg_f, mid + pad)
        if left_end > sa + 2 and sb > right_start + 2:
            queue.insert(0, (right_start, sb))
            queue.insert(0, (sa, left_end))
        else:
            phrases.append((sa, sb))
    return phrases


def _clean_midi_contour(f0_midi: np.ndarray, fconf: np.ndarray) -> np.ndarray:
    """Suppress transient `>= 6.5`-semitone fifth/octave pitch-tracker harmonic flips."""
    n = len(f0_midi)
    out = f0_midi.astype(np.float64, copy=True)
    voiced_vals = out[(out > 20.0) & (fconf >= 0.55)]
    if len(voiced_vals) < 5:
        return out
    base_med = float(np.median(voiced_vals))
    for i in range(n):
        if out[i] <= 20.0:
            continue
        lo = max(0, i - 30)
        hi = min(n, i + 31)
        loc = out[lo:hi][(out[lo:hi] > 20.0) & (fconf[lo:hi] >= 0.55)]
        ref = float(np.median(loc)) if len(loc) >= 5 else base_med
        if abs(out[i] - ref) >= 6.5:
            out[i] = ref
    return out


def _segment_vocable_pulses(
    eff_db: np.ndarray,
    onset_strength: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    sa: int,
    sb: int,
    *,
    lead_db: np.ndarray | None = None,
    f0_midi: np.ndarray | None = None,
    fconf: np.ndarray | None = None,
    note_step_st: np.ndarray | None = None,
    word_changepoint_score: np.ndarray | None = None,
    loud_floor_db: float | None = None,
    breath_floor_db: float | None = None,
) -> tuple[str, list[tuple[float, float]]]:
    """Detect sung vocable token (`'Ah'` / `'Ooh'` / `'Mmm'`) and physical pulse spans inside `[sa, sb)`.

    Replaces uniform equal-width slicing and 100%-duty-cycle stretching with general singing physics:
    1. Snaps first pulse onset `pf0` to actual vocal phonation attack near `sa`.
    2. Detects interior re-articulations (`>= 0.50 s` spacing) from de-glitched semitone pitch steps,
       `lead_db` local valleys + onset/changepoint attacks, or catch-breath voiced re-entrances.
    3. Releases each pulse at post-plateau `lead_db` (`-11.5 dB` from pulse peak) / voicing decay.
    Strictly invariant to any constant `+/- K dB` gain offset on `lead_db`.
    """
    n_len = sb - sa
    ctc_clean = _sanitize_ctc_map(ctc_map, target_nf=max(sb, len(eff_db))) or {}
    scores = {"Ah": 0.0, "Ooh": 0.0, "Mmm": 0.0}
    if n_len > 0:
        if "a" in ctc_clean:
            pa = np.exp(np.clip(np.asarray(ctc_clean["a"][sa:sb], dtype=np.float32), -40.0, 0.0))
            ph = (
                np.exp(np.clip(np.asarray(ctc_clean["h"][sa:sb], dtype=np.float32), -40.0, 0.0))
                if "h" in ctc_clean
                else np.zeros_like(pa)
            )
            scores["Ah"] = float(np.percentile(pa + 0.5 * ph, 85))
        if "o" in ctc_clean or "u" in ctc_clean:
            po = (
                np.exp(np.clip(np.asarray(ctc_clean["o"][sa:sb], dtype=np.float32), -40.0, 0.0))
                if "o" in ctc_clean
                else np.zeros(n_len, dtype=np.float32)
            )
            pu = (
                np.exp(np.clip(np.asarray(ctc_clean["u"][sa:sb], dtype=np.float32), -40.0, 0.0))
                if "u" in ctc_clean
                else np.zeros(n_len, dtype=np.float32)
            )
            scores["Ooh"] = float(np.percentile(po + 0.7 * pu, 85))
        if "m" in ctc_clean:
            pm = np.exp(np.clip(np.asarray(ctc_clean["m"][sa:sb], dtype=np.float32), -40.0, 0.0))
            scores["Mmm"] = float(np.percentile(pm, 85))

    base_tok = "Ah"
    if scores["Ooh"] > max(scores["Ah"] * 1.35, 0.025):
        base_tok = "Ooh"
    elif scores["Mmm"] > max(scores["Ah"] * 1.5, scores["Ooh"] * 1.35, 0.035):
        base_tok = "Mmm"

    if n_len < 4:
        t0 = round(sa * frame_s, 3)
        return base_tok, [(t0, round(max(t0 + 0.18, sb * frame_s), 3))]

    eff_clean = _sanitize_db_f32(eff_db)
    sub_eff = eff_clean[sa:sb]
    sub_lead = (
        _sanitize_db_f32(lead_db[sa:sb])
        if (lead_db is not None and len(lead_db) >= sb)
        else sub_eff
    )
    sub_on = (
        _sanitize_aux_f32(onset_strength[sa:sb], n_len, default=0.0, lo=0.0, hi=100.0)
        if len(onset_strength) >= sb
        else np.zeros(n_len, dtype=np.float32)
    )
    sub_fc = (
        _sanitize_aux_f32(fconf[sa:sb], n_len, default=0.0, lo=0.0, hi=1.0)
        if (fconf is not None and len(fconf) >= sb)
        else np.ones(n_len, dtype=np.float32)
    )
    sub_midi_raw = (
        _sanitize_aux_f32(f0_midi[sa:sb], n_len, default=0.0, lo=0.0, hi=140.0)
        if (f0_midi is not None and len(f0_midi) >= sb)
        else np.zeros(n_len, dtype=np.float32)
    )
    sub_midi = _clean_midi_contour(sub_midi_raw, sub_fc)
    sub_step = (
        _sanitize_aux_f32(note_step_st[sa:sb], n_len, default=0.0, lo=0.0, hi=48.0)
        if (note_step_st is not None and len(note_step_st) >= sb)
        else np.zeros(n_len, dtype=np.float32)
    )
    sub_wcp = (
        _sanitize_aux_f32(word_changepoint_score[sa:sb], n_len, default=0.0, lo=0.0, hi=100.0)
        if (word_changepoint_score is not None and len(word_changepoint_score) >= sb)
        else np.zeros(n_len, dtype=np.float32)
    )

    p85_lead = float(np.percentile(sub_lead, 85))
    p85_eff = float(np.percentile(sub_eff, 85))
    l_fl = _safe_finite_float(loud_floor_db, p85_eff - 14.0, lo=-140.0, hi=60.0)
    b_fl = _safe_finite_float(breath_floor_db, l_fl - 7.5, lo=-140.0, hi=60.0)

    # 1. Snap pf0 to real first vocal phonation attack near sa
    open_lim = min(n_len - 2, max(2, int(round(0.32 / frame_s))))
    pf0 = 0
    if sub_lead[0] < p85_lead - 9.0 or sub_fc[0] < 0.55 or sub_eff[0] < l_fl + 1.0:
        for k in range(open_lim):
            if sub_lead[k] >= p85_lead - 7.5 and sub_fc[k] >= 0.60 and sub_eff[k] >= l_fl + 1.5:
                pf0 = (
                    max(0, k - 1)
                    if (k > 0 and sub_on[k - 1] >= 0.35 and sub_fc[k - 1] >= 0.50)
                    else k
                )
                break

    # 2. Clean sustained pitch-step contour (comparing 240 ms before vs 240 ms after)
    win_p = max(4, int(round(0.24 / frame_s)))
    clean_pitch_step = np.zeros(n_len, dtype=np.float64)
    for k in range(win_p, n_len - win_p):
        b_slice = sub_midi[k - win_p : k]
        a_slice = sub_midi[k : k + win_p]
        b_valid = b_slice[(b_slice > 20.0) & (sub_fc[k - win_p : k] >= 0.55)]
        a_valid = a_slice[(a_slice > 20.0) & (sub_fc[k : k + win_p] >= 0.55)]
        if len(b_valid) >= int(0.6 * win_p) and len(a_valid) >= int(0.6 * win_p):
            step_mag = abs(float(np.median(a_valid)) - float(np.median(b_valid)))
            if step_mag <= 6.2:
                clean_pitch_step[k] = step_mag

    val_w = max(3, int(round(0.22 / frame_s)))
    lead_valley = np.zeros(n_len, dtype=np.float64)
    db_rise = np.zeros(n_len, dtype=np.float64)
    lag = max(1, int(round(0.10 / frame_s)))
    if n_len > lag:
        db_rise[lag:] = np.maximum(0.0, sub_lead[lag:] - sub_lead[:-lag])
    for k in range(val_w, n_len - val_w):
        l_max = float(np.max(sub_lead[k - val_w : k]))
        r_max = float(np.max(sub_lead[k : k + val_w + 1]))
        dip_min = float(np.min(sub_lead[max(0, k - 2) : min(n_len, k + 2)]))
        lead_valley[k] = max(0.0, min(l_max, r_max) - dip_min)

    min_sep_f = max(4, int(round(0.50 / frame_s)))
    breath_tail_f = max(4, int(round(0.34 / frame_s)))
    pitch_tail_f = max(breath_tail_f, int(round(0.68 / frame_s)))

    # Identify intra-phrase catch-breath frames so pre-breath pitch droop (within 0.68s before a breath)
    # is guarded identically to phrase-final pre-release pitch droop
    catch_breath_mask = (sub_lead < p85_lead - 7.5) & ((sub_fc < 0.52) | (sub_eff < l_fl + 1.5))
    breath_run_starts: list[int] = []
    in_br = False
    br0 = 0
    min_br_f = max(3, int(round(0.08 / frame_s)))
    for idx_b, flg_b in enumerate(list(catch_breath_mask) + [False]):
        if flg_b and not in_br:
            in_br = True
            br0 = idx_b
        elif not flg_b and in_br:
            in_br = False
            if (idx_b - br0) >= min_br_f:
                breath_run_starts.append(br0)

    def _near_release_or_breath(frame_k: int) -> bool:
        if frame_k >= n_len - pitch_tail_f:
            return True
        return any(0 < (bs - frame_k) <= pitch_tail_f for bs in breath_run_starts)

    valid_psteps = [
        clean_pitch_step[k_p]
        for k_p in range(pf0 + min_sep_f, max(pf0 + min_sep_f, n_len - pitch_tail_f))
        if not _near_release_or_breath(k_p)
    ]
    max_pstep = float(max(valid_psteps)) if valid_psteps else 0.0
    pstep_floor = max(0.66, 0.32 * max_pstep) if max_pstep >= 2.2 else 0.66

    reart_score = np.zeros(n_len, dtype=np.float64)
    for k in range(pf0 + min_sep_f, n_len - breath_tail_f):
        pre_lo = max(pf0 + 2, k - int(round(0.45 / frame_s)))
        had_breath = bool(np.sum(catch_breath_mask[pre_lo:k]) >= min_br_f)
        is_reentry = (
            had_breath
            and sub_fc[k] >= 0.62
            and sub_lead[k] >= p85_lead - 6.5
            and (sub_fc[k - 1] < 0.62 or sub_lead[k - 1] < p85_lead - 6.5)
        )
        if is_reentry:
            reart_score[k] = 5.0 + 0.2 * db_rise[k]
            continue

        if any(0 < (bs - k) <= breath_tail_f for bs in breath_run_starts):
            continue
        if sub_fc[k] < 0.58 or sub_lead[k] < p85_lead - 8.0:
            continue

        near_rel = _near_release_or_breath(k)
        ps = clean_pitch_step[k]
        raw_st = min(6.0, float(sub_step[k])) if sub_step[k] < 6.5 else 0.0
        p_sig = 0.0
        if (
            ps >= pstep_floor
            and raw_st >= 0.45
            and (not near_rel or (sub_on[k] >= 0.22 and lead_valley[k] >= 2.5))
        ):
            p_sig = 0.65 * ps + 0.35 * raw_st

        v_sig = 0.0
        if lead_valley[k] >= 3.8 and sub_on[k] >= 0.16 and sub_wcp[k] >= 1.50:
            v_sig = 0.45 * lead_valley[k] + 2.2 * float(sub_on[k]) + 0.35 * float(sub_wcp[k])

        reart_score[k] = max(p_sig, v_sig + 0.4 * p_sig)

    cand_peaks: list[int] = []
    k = pf0 + min_sep_f
    while k < n_len - breath_tail_f:
        if reart_score[k] >= 0.68:
            w_end = min(n_len - breath_tail_f, k + int(round(0.24 / frame_s)))
            best_k = k + int(np.argmax(reart_score[k:w_end]))
            if not cand_peaks or (best_k - cand_peaks[-1]) >= min_sep_f:
                cand_peaks.append(best_k)
                k = best_k + min_sep_f
                continue
        k += 1

    dur_s = (n_len - pf0) * frame_s
    max_pulses = max(1, min(6, int(round(dur_s / 0.85))))
    if 1 + len(cand_peaks) > max_pulses:
        keep_rest = sorted(cand_peaks, key=lambda pf: float(reart_score[pf]), reverse=True)[
            : max_pulses - 1
        ]
        cand_peaks = sorted(keep_rest)

    peak_frames = [pf0] + cand_peaks

    # 3. True post-plateau acoustic/voicing release per pulse
    spans: list[tuple[float, float]] = []
    min_pulse_f = max(4, int(round(0.18 / frame_s)))
    for pi, pf in enumerate(peak_frames):
        next_pf = peak_frames[pi + 1] if (pi + 1 < len(peak_frames)) else n_len
        core_hi = max(pf + 2, min(next_pf, pf + int(round(2.5 / frame_s))))
        pulse_pk_lead = float(np.percentile(sub_lead[pf:core_hi], 90))

        end_f = next_pf
        if pi + 1 < len(peak_frames):
            voiced_core = np.flatnonzero(
                (sub_lead[pf:next_pf] >= pulse_pk_lead - 4.0) & (sub_fc[pf:next_pf] >= 0.60)
            )
            first_plateau = (pf + int(voiced_core[0])) if len(voiced_core) > 0 else pf
            rel_start = max(pf + min_pulse_f, first_plateau + 2)
            for rf in range(rel_start, next_pf):
                lead_dropped = sub_lead[rf] <= pulse_pk_lead - 10.5
                voicing_lost = (sub_fc[rf] < 0.48) and (sub_lead[rf] <= pulse_pk_lead - 5.5)
                floor_crossed = sub_eff[rf] <= b_fl + 1.5 and sub_lead[rf] <= pulse_pk_lead - 8.0
                if lead_dropped or voicing_lost or floor_crossed:
                    rem = min(next_pf, rf + 3)
                    if (
                        np.mean(sub_lead[rf:rem] <= pulse_pk_lead - 6.0) >= 0.6
                        or np.mean(sub_fc[rf:rem] < 0.52) >= 0.6
                    ):
                        end_f = rf
                        break
        else:
            strong_mask = (sub_lead[pf:n_len] >= pulse_pk_lead - 9.5) & (sub_fc[pf:n_len] >= 0.55)
            strong_idx = np.flatnonzero(strong_mask)
            last_strong = pf + int(strong_idx[-1]) if len(strong_idx) > 0 else (pf + min_pulse_f)
            end_f = min(n_len, last_strong + 1)
            max_tail = min(n_len, last_strong + int(round(0.45 / frame_s)))
            for rf in range(last_strong + 1, max_tail):
                if (
                    sub_lead[rf] <= pulse_pk_lead - 11.5
                    or sub_fc[rf] < 0.52
                    or (sub_eff[rf] <= b_fl - 0.5 and sub_lead[rf] <= pulse_pk_lead - 9.5)
                ):
                    end_f = rf
                    break
                end_f = rf + 1

        t0 = round((sa + pf) * frame_s, 3)
        t1 = round(max(t0 + 0.18, (sa + end_f) * frame_s), 3)
        spans.append((t0, t1))

    return base_tok, spans


def _has_partial_line_spillover(
    cand_tokens: list[str],
    cand_start_s: float,
    cand_end_s: float,
    nearby_entries: list[tuple[float, float, Line, float]],
) -> bool:
    """Veto candidate ASR chunks that duplicate or spill over from misaligned nearby lines,
    while permitting genuinely repeated complete chorus lines whose sibling line already
    consumed its own temporally-local ASR tokens via global DP-LCS.
    """
    cand_norm = [_latin_alpha_key(t) for t in cand_tokens if _latin_alpha_key(t)]
    if not cand_norm:
        return True
    cand_joined = "".join(cand_norm)

    for ln_s, ln_e, ln, ln_lcs_cov in nearby_entries:
        ln_norm = [_latin_alpha_key(w.text) for w in ln.words if _latin_alpha_key(w.text)]
        if not ln_norm:
            continue
        ln_set = set(ln_norm)
        ln_prefixes = {w[:4] for w in ln_norm if len(w) >= 4}
        ln_joined = "".join(ln_norm)

        is_overlap = False
        if len(cand_joined) >= 4 and cand_joined in ln_joined:
            is_overlap = True
        else:
            hits = sum(
                1 for ct in cand_norm if ct in ln_set or (len(ct) >= 4 and ct[:4] in ln_prefixes)
            )
            if (hits / float(len(cand_norm))) >= 0.50:
                is_overlap = True

        if not is_overlap:
            continue

        # Allow a genuinely repeated full chorus line ONLY when:
        # 1) The nearby surviving line already matched >= 70% of its own words to its OWN local ASR chunks,
        # 2) The candidate is a complete multi-word performance (>= 2 words and >= 80% of nearby line length),
        # 3) The candidate is temporally disjoint from the nearby line (>= 0.12s separation).
        temporally_disjoint = (cand_start_s >= ln_e + 0.12) or (cand_end_s <= ln_s - 0.12)
        is_complete_repeat = (
            len(cand_norm) >= 2
            and len(cand_norm) >= int(math.ceil(0.80 * len(ln_norm)))
            and ln_lcs_cov >= 0.70
            and temporally_disjoint
        )
        if not is_complete_repeat:
            return True

    return False


def reconcile_uncovered_foreground_lead_vocals(
    lines: list[Line],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    asr_doc: dict[str, Any] | None = None,
    min_gap_s: float = 2.4,
    min_lexical_gap_s: float = 0.70,
    min_island_s: float = 1.4,
    min_lead_over_backing_db: float = 5.0,
    min_f0_confidence: float = 0.80,
    include_lexical_backing_callouts: bool = False,
) -> VocalReconciliationResult:
    """Detect and reconstruct missing vocal lines inside uncovered gaps.

    Decouples two strictly non-overlapping recovery paths:
    1. `kind="lexical_asr"`: Scans uncovered gaps `>= min_lexical_gap_s` (`0.70 s`, including
       leading and trailing spans) for unmatched `Cohere Verbatim ASR` phrases verified by
       `Wav2Vec2 CTC` word/span posteriors and vocal activity. Never falls through to vocables.
    2. `kind="lead_vocalization"`: Scans interior gaps `>= min_gap_s` (`2.4 s` with `0.40 s` margin,
       i.e. `>= 3.20 s` raw gap) with separated `lead - backing >= +5.0 dB`, voiced
       `f0_confidence >= 0.80`, and zero consonant-bearing lexical ASR chunks.
    """
    if not lines or lead_levels_db is None or backing_levels_db is None:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())
    if not lead_levels_db or not backing_levels_db:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    F = _safe_finite_float(getattr(profile, "frame_s", None), 0.0)
    raw_eff = getattr(profile, "eff_db", None)
    if raw_eff is None or F <= 0.0:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())
    eff = _sanitize_db_f32(raw_eff)
    NF = len(eff)
    if NF < 20:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    stem_fs = _safe_finite_float(stem_frame_s, 0.05)
    if stem_fs <= 0.0:
        stem_fs = 0.05
    l_arr = _sanitize_db_f32(lead_levels_db)
    b_arr = _sanitize_db_f32(backing_levels_db)
    is_gutted = _is_lead_globally_gutted(l_arr.tolist(), b_arr.tolist())
    raw_dur = _safe_finite_float(getattr(profile, "duration", None), NF * F)
    dur_total = raw_dur if raw_dur > 0.0 else float(NF * F)
    p85_eff_all = float(np.percentile(eff, 85))
    loud_fl = _safe_finite_float(
        getattr(profile, "loud_floor_db", None), p85_eff_all - 14.0, lo=-140.0, hi=60.0
    )
    breath_fl = _safe_finite_float(
        getattr(profile, "breath_floor_db", None), loud_fl - 7.5, lo=-140.0, hi=60.0
    )

    vo = _sanitize_aux_f32(getattr(profile, "f0_voiced", None), NF, default=0.0, lo=0.0, hi=1.0)
    raw_fc = getattr(profile, "f0_confidence", None)
    fconf = (
        _sanitize_aux_f32(raw_fc, NF, default=0.0, lo=0.0, hi=1.0)
        if (raw_fc is not None and len(raw_fc) > 0)
        else (vo > 0.0).astype(np.float32)
    )
    fmidi = _sanitize_aux_f32(getattr(profile, "f0_midi", None), NF, default=0.0, lo=0.0, hi=140.0)
    ons = _sanitize_aux_f32(
        getattr(profile, "onset_strength", None), NF, default=0.0, lo=0.0, hi=100.0
    )
    step_st = _sanitize_aux_f32(
        getattr(profile, "note_step_st", None), NF, default=0.0, lo=0.0, hi=48.0
    )
    wcp = _sanitize_aux_f32(
        getattr(profile, "word_changepoint_score", None), NF, default=0.0, lo=0.0, hi=100.0
    )
    off = _sanitize_aux_f32(
        getattr(profile, "offset_release_score", None), NF, default=0.0, lo=0.0, hi=100.0
    )
    ctc_clean_prof = _sanitize_ctc_map(
        getattr(profile, "ctc_char_log_posteriors", None), target_nf=NF
    )

    lead_20 = _resample_stem_to_profile(l_arr, stem_fs, NF, F)
    back_20 = _resample_stem_to_profile(b_arr, stem_fs, NF, F)
    l_minus_b_20 = lead_20 - back_20

    timed_lines: list[tuple[float, float, Line]] = []
    for ln in lines:
        ws = [
            float(w.start)
            for w in ln.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        we = [float(w.end) for w in ln.words if w.end is not None and math.isfinite(float(w.end))]
        if ws and we:
            timed_lines.append((min(ws), max(we), ln))
    if not timed_lines:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    timed_lines.sort(key=lambda x: x[0])

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if raw_chunks else []

    # Global DP-LCS correspondence between existing lines and clean_chunks
    ref_flat: list[tuple[int, str]] = []
    for l_idx, (_ls, _le, ln) in enumerate(timed_lines):
        for w in ln.words:
            ref_flat.append((l_idx, _normalize_reconciler_token(w.text)))
    ref_toks = [x[1] for x in ref_flat]
    asr_toks = [_normalize_reconciler_token(str(c.get("text", ""))) for c in clean_chunks]

    unamb_map = match_unambiguous_lcs_pairs(ref_toks, asr_toks)
    det_map = match_deterministic_exact_lcs_pairs(ref_toks, asr_toks)
    lcs_used = set(unamb_map.values()) | set(det_map.values())

    # Compute per-line local DP-LCS ASR coverage so repeat-chorus lines can be distinguished
    # from misaligned lines whose ASR tokens drifted into an adjacent gap
    line_word_totals = [len(ln.words) for _, _, ln in timed_lines]
    line_local_hits = [0] * len(timed_lines)
    merged_ref_map = dict(det_map)
    merged_ref_map.update(unamb_map)
    for r_i, a_i in merged_ref_map.items():
        l_idx = ref_flat[r_i][0]
        ls_k, le_k, _ = timed_lines[l_idx]
        ch_a = clean_chunks[a_i]
        cs_a, ce_a = ch_a.get("start"), ch_a.get("end")
        if cs_a is not None and ce_a is not None:
            mid_a = 0.5 * (float(cs_a) + float(ce_a))
            if ls_k - 1.25 <= mid_a <= le_k + 1.25:
                line_local_hits[l_idx] += 1
    line_lcs_cov = [
        (line_local_hits[k] / float(max(1, line_word_totals[k]))) for k in range(len(timed_lines))
    ]

    new_lines: list[Line] = []
    audit_records: list[ReconciledVocalLineInfo] = []
    lexical_covered_spans: list[tuple[float, float]] = []

    # =========================================================================
    # PATH 1: Decoupled Lexical Free-ASR Gap Reconciler (kind="lexical_asr")
    # =========================================================================
    if clean_chunks and ctc_clean_prof:
        lex_margin = 0.12
        # Tuple: (g0, g1, hard_prev_end, hard_next_start, next_line_idx)
        lex_gaps: list[tuple[float, float, float, float, int]] = []
        if timed_lines[0][0] - lex_margin >= min_lexical_gap_s:
            lex_gaps.append((0.0, timed_lines[0][0] - lex_margin, 0.0, timed_lines[0][0], 0))
        max_e = timed_lines[0][1]
        for idx_next, (s_n, e_n, _ln_n) in enumerate(timed_lines[1:], 1):
            g0 = max_e + lex_margin
            g1 = s_n - lex_margin
            if (g1 - g0) >= min_lexical_gap_s:
                lex_gaps.append((g0, g1, max_e, s_n, idx_next))
            if e_n > max_e:
                max_e = e_n
        if dur_total - (max_e + lex_margin) >= min_lexical_gap_s:
            lex_gaps.append((max_e + lex_margin, dur_total, max_e, dur_total, len(timed_lines)))

        used_midpoints_in_song = [
            0.5 * (float(clean_chunks[ci]["start"]) + float(clean_chunks[ci]["end"]))
            for ci in lcs_used
            if clean_chunks[ci].get("start") is not None and clean_chunks[ci].get("end") is not None
        ]

        for g0, g1, prev_e, next_s, idx_next in lex_gaps:
            min_ch_start = 0.0 if prev_e <= 0.0 else (g0 - 0.02)
            max_ch_end = (dur_total + 0.5) if next_s >= dur_total else (g1 + 0.02)
            gap_chunks = [
                clean_chunks[ci]
                for ci in range(len(clean_chunks))
                if ci not in lcs_used
                and clean_chunks[ci].get("start") is not None
                and clean_chunks[ci].get("end") is not None
                and float(clean_chunks[ci]["start"]) >= min_ch_start
                and float(clean_chunks[ci]["end"]) <= max_ch_end
                and g0
                <= 0.5 * (float(clean_chunks[ci]["start"]) + float(clean_chunks[ci]["end"]))
                <= g1
                and _normalize_reconciler_token(str(clean_chunks[ci].get("text", "")))
            ]
            if not gap_chunks:
                continue

            clusters: list[list[dict[str, Any]]] = [[gap_chunks[0]]]
            for ch in gap_chunks[1:]:
                if float(ch["start"]) - float(clusters[-1][-1]["end"]) > 0.80:
                    clusters.append([ch])
                else:
                    clusters[-1].append(ch)

            for cl in clusters:
                tok_norms = [nt for c in cl if (nt := _normalize_reconciler_token(str(c["text"])))]
                lex_toks = [t for t in tok_norms if not is_nonlexical_word(t)]
                if not lex_toks:
                    continue

                uniq_alpha = {_latin_alpha_key(t) for t in lex_toks if _latin_alpha_key(t)}
                if len(uniq_alpha) == 1 and next(iter(uniq_alpha)) in _SHORT_SCAT_SYLLABLES:
                    continue

                is_single_word = len(lex_toks) == 1
                if is_single_word and (
                    lex_toks[0] in _WEAK_SINGLE_FUNC_WORDS or len(_latin_alpha_key(lex_toks[0])) < 4
                ):
                    continue

                raw_ts0 = float(cl[0]["start"])
                raw_ts1 = max(raw_ts0 + 0.08, float(cl[-1]["end"]))
                if (raw_ts1 - raw_ts0) < (0.55 if is_single_word else 0.34):
                    continue

                # Misaligned-existing-line sandwich guard: if DP-LCS-matched chunks from an
                # existing misaligned line sit inside this same gap right next to [raw_ts0, raw_ts1],
                # then cl is just 1-2 misheard words inside an already-present line!
                if any(
                    (g0 + 0.15 <= um <= g1 - 0.15) and (raw_ts0 - 0.75 <= um <= raw_ts1 + 0.75)
                    for um in used_midpoints_in_song
                ):
                    continue

                nearby_entries = [
                    (sk, ek, ln_k, line_lcs_cov[k_i])
                    for k_i, (sk, ek, ln_k) in enumerate(timed_lines)
                    if abs(k_i - idx_next) <= 2 or (ek >= raw_ts0 - 6.0 and sk <= raw_ts1 + 6.0)
                ]
                if _has_partial_line_spillover(tok_norms, raw_ts0, raw_ts1, nearby_entries):
                    continue

                sa = max(0, min(NF - 2, int(round(raw_ts0 / F))))
                sb = max(sa + 2, min(NF, int(round(raw_ts1 / F)) + 1))
                snr_p80 = float(np.percentile(eff[sa:sb], 80) - loud_fl)
                fc_mean = float(np.mean(fconf[sa:sb]))
                fc_p75 = float(np.percentile(fconf[sa:sb], 75))
                vo_mean = float(np.mean(vo[sa:sb] > 0.0))

                li0 = max(0, int(raw_ts0 / stem_fs))
                li1 = min(len(l_arr), max(li0 + 1, int(raw_ts1 / stem_fs) + 1))
                if li1 > len(b_arr):
                    continue
                ldb = float(np.percentile(l_arr[li0:li1], 75))
                bdb = float(np.percentile(b_arr[li0:li1], 75))
                l_minus_b = ldb - bdb

                if not (
                    math.isfinite(snr_p80)
                    and math.isfinite(fc_mean)
                    and math.isfinite(fc_p75)
                    and math.isfinite(vo_mean)
                    and math.isfinite(l_minus_b)
                ):
                    continue

                # Singing vocal presence check (using p75 fconf so unvoiced consonants in lexical
                # phrases don't penalize voiced vowel nuclei, while rejecting quiet spoken chatter!)
                if snr_p80 < 4.5 or vo_mean < 0.42 or fc_p75 < 0.68:
                    continue
                if not is_gutted:
                    if (
                        not include_lexical_backing_callouts
                        and l_minus_b < min_lead_over_backing_db
                    ):
                        continue
                else:
                    if is_single_word or snr_p80 < 5.0 or fc_p75 < 0.75:
                        continue

                if not _verify_lexical_chunks_ctc(
                    cl,
                    ctc_clean_prof,
                    F,
                    is_single_word=is_single_word,
                    is_gutted_stem=is_gutted,
                ):
                    continue

                # Clamp outer edges strictly inside [prev_e + 0.02, next_s - 0.02] to prevent overlaps
                lo_bound = 0.0 if prev_e <= 0.0 else round(prev_e + 0.02, 3)
                hi_bound = round(dur_total, 3) if next_s >= dur_total else round(next_s - 0.02, 3)
                words_asr: list[Word] = []
                cur_t = lo_bound
                for idx_c, ch in enumerate(cl):
                    rem_words = len(cl) - 1 - idx_c
                    max_s = round(hi_bound - 0.06 * (rem_words + 1), 3)
                    ws = round(min(max_s, max(cur_t, float(ch["start"]))), 3)
                    max_e_w = round(hi_bound - 0.06 * rem_words, 3)
                    we = round(min(max_e_w, max(ws + 0.06, float(ch["end"]))), 3)
                    if we <= ws:
                        words_asr = []
                        break
                    words_asr.append(
                        Word(
                            text=str(ch["text"]).strip(),
                            start=ws,
                            end=we,
                            confidence=0.78,
                            provenance="free_asr_gap_reconciler",
                        )
                    )
                    cur_t = we
                if not words_asr:
                    continue

                clamped_s0 = float(words_asr[0].start)  # type: ignore[arg-type]
                clamped_s1 = float(words_asr[-1].end)  # type: ignore[arg-type]
                new_lines.append(Line(words=words_asr))
                lexical_covered_spans.append((clamped_s0, clamped_s1))
                audit_records.append(
                    ReconciledVocalLineInfo(
                        start_s=clamped_s0,
                        end_s=clamped_s1,
                        text=" ".join(w.text for w in words_asr),
                        kind="lexical_asr",
                        lead_minus_backing_db=round(l_minus_b, 2),
                        mean_f0_confidence=round(fc_mean, 3),
                        pulse_count=len(words_asr),
                    )
                )

    # =========================================================================
    # PATH 2: Decoupled Foreground-Lead Vocable Reconciler (kind="lead_vocalization")
    # =========================================================================
    if not is_gutted and len(timed_lines) >= 2:
        voc_gaps: list[tuple[float, float, float, float]] = []
        max_end_so_far = timed_lines[0][1]
        for s_next, e_next, _ln_next in timed_lines[1:]:
            # Preserve conservative >= min_gap_s + 0.80 (>= 3.20 s) gap gate, while scanning up to
            # [max_end + 0.08, s_next - 0.06] so phrase-final vocable pulses aren't amputated 400ms early
            if (s_next - 0.40) - (max_end_so_far + 0.40) >= min_gap_s:
                voc_gaps.append((max_end_so_far + 0.08, s_next - 0.06, max_end_so_far, s_next))
            if e_next > max_end_so_far:
                max_end_so_far = e_next

        for g0, g1, hard_prev_end, hard_next_start in voc_gaps:
            i0 = max(0, int(round(g0 / F)))
            i1 = min(NF, int(round(g1 / F)))
            if i1 - i0 < int(round(min_island_s / F)):
                continue

            strict_voiced = (
                (eff[i0:i1] > loud_fl + 3.5) & (vo[i0:i1] > 0.0) & (fconf[i0:i1] >= 0.58)
            )
            core_active = strict_voiced.copy()
            sv_idx = np.flatnonzero(strict_voiced)
            max_hold_bridge_f = max(1, int(round(0.42 / F)))
            for a_k, b_k in zip(sv_idx, sv_idx[1:], strict=False):
                if 1 < (b_k - a_k) <= max_hold_bridge_f:
                    sl_e = eff[i0 + a_k : i0 + b_k]
                    sl_lb = l_minus_b_20[i0 + a_k : i0 + b_k]
                    if (
                        np.all(sl_e > loud_fl + 6.5)
                        and float(np.percentile(sl_lb, 50)) >= min_lead_over_backing_db
                    ):
                        core_active[a_k:b_k] = True

            extended = core_active.copy()
            for k in range(1, len(extended)):
                if not extended[k] and extended[k - 1]:
                    f_abs = i0 + k
                    if vo[f_abs] > 0.0 and fconf[f_abs] >= 0.55 and eff[f_abs] >= breath_fl - 2.0:
                        extended[k] = True

            on_idx = np.flatnonzero(extended)
            micro_f = max(1, int(round(0.10 / F)))
            for a_k, b_k in zip(on_idx, on_idx[1:], strict=False):
                if 1 < (b_k - a_k) <= micro_f and np.all(eff[i0 + a_k : i0 + b_k] > loud_fl + 2.0):
                    extended[a_k:b_k] = True

            raw_islands: list[tuple[int, int]] = []
            in_isl = False
            st_r = 0
            for rk, flg in enumerate(list(extended) + [False]):
                if flg and not in_isl:
                    in_isl = True
                    st_r = rk
                elif not flg and in_isl:
                    in_isl = False
                    if (rk - st_r) * F >= 0.85:
                        raw_islands.append((i0 + st_r, i0 + rk))

            grouped_islands: list[tuple[int, int]] = []
            has_grouped_tail: list[bool] = []
            for ia, ib in raw_islands:
                dur_i = (ib - ia) * F
                v_fc = fconf[ia:ib][vo[ia:ib] > 0.0]
                fc_i = float(np.mean(v_fc)) if len(v_fc) > 0 else 0.0
                if (
                    grouped_islands
                    and not has_grouped_tail[-1]
                    and dur_i < min_island_s
                    and (grouped_islands[-1][1] - grouped_islands[-1][0]) * F >= min_island_s
                    and (ia - grouped_islands[-1][1]) * F <= 0.60
                    and fc_i >= min_f0_confidence
                ):
                    grouped_islands[-1] = (grouped_islands[-1][0], ib)
                    has_grouped_tail[-1] = True
                elif dur_i >= min_island_s:
                    grouped_islands.append((ia, ib))
                    has_grouped_tail.append(False)

            for sa_raw, sb_raw in grouped_islands:
                sub_phrases = _split_island_at_breath_troughs(
                    eff,
                    vo,
                    F,
                    sa_raw,
                    sb_raw,
                    loud_floor_db=loud_fl,
                    breath_floor_db=breath_fl,
                    lead_db=lead_20,
                    fconf=fconf,
                    off_rel=off,
                )
                for sa, sb in sub_phrases:
                    p_dur = (sb - sa) * F
                    if p_dur < min_island_s:
                        continue
                    t_a = sa * F
                    t_b = sb * F
                    if any(
                        min(t_b, le1) > max(t_a, ls0) - 0.10 for ls0, le1 in lexical_covered_spans
                    ):
                        continue

                    # Zero overlapping consonant-bearing / multi-token lexical ASR chunks rule:
                    # prevents failed lexical candidates from falling through to "Ah, ah"!
                    chk_lo = max(g0, t_a - 0.15)
                    chk_hi = min(g1, t_b + 0.20)
                    ov_lex_tokens: list[tuple[str, float]] = []
                    for ch in clean_chunks:
                        cs, ce = ch.get("start"), ch.get("end")
                        if cs is None or ce is None:
                            continue
                        cs_f, ce_f = float(cs), float(ce)
                        mid_f = 0.5 * (cs_f + ce_f)
                        if ce_f <= chk_lo or cs_f >= chk_hi or mid_f < g0 or mid_f > g1:
                            continue
                        nt = _normalize_reconciler_token(str(ch.get("text", "")))
                        if not nt or is_nonlexical_word(nt):
                            continue
                        ov_lex_tokens.append((_latin_alpha_key(nt), max(0.0, ce_f - cs_f)))
                    if ov_lex_tokens:
                        # Allow ONLY an isolated single 1-letter open-vowel spike ('i'/'a'/'o', < 0.35s)
                        # inside a >= 2.0s vocable phrase; veto any consonant or multi-word ASR presence!
                        is_single_open_vowel_spike = (
                            len(ov_lex_tokens) == 1
                            and len(ov_lex_tokens[0][0]) <= 1
                            and all(c in "aeiouy" for c in ov_lex_tokens[0][0])
                            and ov_lex_tokens[0][1] < 0.35
                            and p_dur >= 2.0
                        )
                        if not is_single_open_vowel_spike:
                            continue

                    li0 = max(0, int(t_a / stem_fs))
                    li1 = min(len(l_arr), int(t_b / stem_fs) + 1)
                    if li1 <= li0 or li1 > len(b_arr):
                        continue
                    ldb = float(np.percentile(l_arr[li0:li1], 75))
                    bdb = float(np.percentile(b_arr[li0:li1], 75))
                    l_minus_b = ldb - bdb

                    voiced_slice = fconf[sa:sb][vo[sa:sb] > 0.0]
                    vo_frac = float(np.mean(vo[sa:sb] > 0.0))
                    fc_mean = (
                        float(np.mean(voiced_slice))
                        if len(voiced_slice) > 0
                        else float(np.mean(fconf[sa:sb]))
                    )
                    snr_p80 = float(np.percentile(eff[sa:sb], 80) - loud_fl)

                    if (
                        not (
                            math.isfinite(l_minus_b)
                            and math.isfinite(vo_frac)
                            and math.isfinite(fc_mean)
                            and math.isfinite(snr_p80)
                        )
                        or l_minus_b < min_lead_over_backing_db
                        or vo_frac < 0.68
                        or fc_mean < min_f0_confidence
                        or snr_p80 < 5.5
                    ):
                        continue

                    base_tok, pulse_spans = _segment_vocable_pulses(
                        eff,
                        ons,
                        ctc_clean_prof,
                        F,
                        sa,
                        sb,
                        lead_db=lead_20,
                        f0_midi=fmidi,
                        fconf=fconf,
                        note_step_st=step_st,
                        word_changepoint_score=wcp,
                        loud_floor_db=loud_fl,
                        breath_floor_db=breath_fl,
                    )
                    voc_lo = round(hard_prev_end + 0.02, 3)
                    voc_hi = round(hard_next_start - 0.02, 3)
                    clamped_spans: list[tuple[float, float]] = []
                    prev_ps1 = voc_lo
                    for raw_ps0, raw_ps1 in pulse_spans:
                        ps0 = round(max(voc_lo, prev_ps1, float(raw_ps0)), 3)
                        ps1 = round(min(voc_hi, float(raw_ps1)), 3)
                        if (ps1 - ps0) < 0.12:
                            continue
                        clamped_spans.append((ps0, ps1))
                        prev_ps1 = ps1

                    voc_words: list[Word] = []
                    for wi, (ps0, ps1) in enumerate(clamped_spans):
                        is_last = wi == len(clamped_spans) - 1
                        if wi == 0:
                            tok_str = base_tok if is_last else f"{base_tok},"
                        else:
                            tok_str = base_tok.lower() if is_last else f"{base_tok.lower()},"
                        voc_words.append(
                            Word(
                                text=tok_str,
                                start=ps0,
                                end=ps1,
                                confidence=round(min(0.95, fc_mean), 3),
                                provenance="acoustic_lead_vocable_reconciler",
                            )
                        )
                    if voc_words:
                        new_lines.append(Line(words=voc_words))
                        audit_records.append(
                            ReconciledVocalLineInfo(
                                start_s=float(voc_words[0].start),  # type: ignore[arg-type]
                                end_s=float(voc_words[-1].end),  # type: ignore[arg-type]
                                text=" ".join(w.text for w in voc_words),
                                kind="lead_vocalization",
                                lead_minus_backing_db=round(l_minus_b, 2),
                                mean_f0_confidence=round(fc_mean, 3),
                                pulse_count=len(voc_words),
                            )
                        )

    if not new_lines:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    def _min_line_start(ln_obj: Line) -> float | None:
        starts = [
            float(w.start)
            for w in ln_obj.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        return min(starts) if starts else None

    paired_insertions = sorted(
        zip(new_lines, audit_records, strict=True),
        key=lambda pair: (pair[1].start_s, pair[1].end_s),
    )
    existing_min_starts = [_min_line_start(ln_obj) for ln_obj in lines]
    before_buckets: dict[int, list[Line]] = {}
    tail_bucket: list[Line] = []
    for ins_ln, ins_rec in paired_insertions:
        placed = False
        for idx_orig, ex_s in enumerate(existing_min_starts):
            if ex_s is not None and ex_s > ins_rec.start_s:
                before_buckets.setdefault(idx_orig, []).append(ins_ln)
                placed = True
                break
        if not placed:
            tail_bucket.append(ins_ln)

    merged: list[Line] = []
    for idx_orig, ln_obj in enumerate(lines):
        if idx_orig in before_buckets:
            merged.extend(before_buckets[idx_orig])
        merged.append(ln_obj)
    merged.extend(tail_bucket)
    sorted_records = tuple(pair[1] for pair in paired_insertions)
    return VocalReconciliationResult(lines=merged, inserted_lines=sorted_records)


# =============================================================================
# Capability C: Song-Agnostic CTC+ASR Lyric Discrepancy & Mondegreen Auditor
# =============================================================================


def _classify_style_or_coda_blacklist(
    lrc_toks: list[str],
    asr_toks: list[str],
    right_tok: str,
) -> tuple[bool, str]:
    """Return `(is_blacklisted, tag)` for homophones, contractions, vocables, minimal-pair
    resyllabifications, and 1-consonant plural/tense/negation coda drops.
    """
    lrc_join = " ".join(lrc_toks)
    asr_join = " ".join(asr_toks)
    if lrc_join == asr_join:
        return True, "identical"

    if any(c.isdigit() for t in lrc_toks + asr_toks for c in t):
        return True, "digit_token"

    lrc_alpha = "".join(_latin_alpha_key(t) for t in lrc_toks)
    asr_alpha = "".join(_latin_alpha_key(t) for t in asr_toks)
    if not lrc_alpha and not asr_alpha:
        return True, "empty_alpha"
    if lrc_alpha == asr_alpha:
        return True, "orthographic_only"

    for grp in _STYLE_EQUIV_GROUPS:
        if lrc_join in grp and asr_join in grp:
            return True, "homophone_or_colloquial"

    if any(is_nonlexical_word(t) for t in lrc_toks + asr_toks):
        return True, "vocable_variant"

    if len(lrc_toks) == 1 and len(asr_toks) == 1:
        a, b = lrc_alpha, asr_alpha
        if (a.endswith("ing") and b == a[:-1]) or (b.endswith("ing") and a == b[:-1]):
            return True, "ing_g_drop"
        # "I'm" -> "I" coda drop is blacklisted EXCEPT before a bare finite present-tense verb
        # ("I'm know" -> "I know"), which is flagged for review rather than auto-mutated
        if a in ("im", "ive", "id", "ill") and b == "i":
            if a == "im" and _latin_alpha_key(right_tok) in _FINITE_BARE_VERBS_AFTER_I:
                return False, "im_before_finite_verb"
            return True, "contraction_coda_drop"
        if b in ("im", "ive", "id", "ill") and a == "i":
            return True, "contraction_coda_add"
        if (a, b) in {
            ("cant", "can"),
            ("can", "cant"),
            ("dont", "don"),
            ("wont", "won"),
            ("didnt", "didn"),
            ("isnt", "isn"),
            ("arent", "aren"),
        }:
            return True, "negation_coda_drop"
        for suf in ("s", "es", "d", "ed", "t", "n", "m", "ll", "ve", "re"):
            if a == b + suf or b == a + suf:
                return True, f"coda_suffix_{suf}"
        for s1, s2 in (("ing", "e"), ("ing", ""), ("s", "ed"), ("ed", "s"), ("en", "e")):
            if (a.endswith(s1) and a[: -len(s1)] + s2 == b) or (
                b.endswith(s1) and b[: -len(s1)] + s2 == a
            ):
                return True, "inflection_variant"

    # Near-homophonous resyllabification / single-consonant coda reduction ("awake" <-> "a way", "just own" <-> "disown")
    if len(lrc_alpha) >= 4 and len(asr_alpha) >= 4:
        sim = difflib.SequenceMatcher(a=lrc_alpha, b=asr_alpha, autojunk=False).ratio()
        if sim >= 0.72 and (
            len(lrc_toks) != len(asr_toks) or abs(len(lrc_alpha) - len(asr_alpha)) <= 1
        ):
            return True, "near_homophone_resyllabification"
        if len(lrc_toks) != len(asr_toks) and sim >= 0.65:
            return True, "multiword_coda_resyllabification"

    return False, ""


def _split_editorial_wrappers(raw_text: str) -> tuple[str, str, str]:
    """Split `raw_text` into `(leading_wrappers, core_token, trailing_wrappers)`."""
    s = str(raw_text or "")
    i = 0
    j = len(s)
    while i < j and s[i] in _LEADING_WRAP_CHARS:
        i += 1
    while j > i and s[j - 1] in _TRAILING_WRAP_CHARS:
        j -= 1
    return s[:i], s[i:j], s[j:]


def _apply_casing_and_wrappers(
    orig_words: list[Word],
    new_raw_tokens: list[str],
    *,
    is_line_start: bool,
) -> list[Word]:
    """Re-wrap replacement tokens with original editorial punctuation/parens/casing and preserve
    `role`, `audio_route`, `acoustic_lane`, and overall `[start, end]` span (`AGENTS.md` §4).
    """
    if not orig_words or not new_raw_tokens:
        return list(orig_words)

    lead_wrap, first_core, _ = _split_editorial_wrappers(orig_words[0].text)
    _, _, trail_wrap = _split_editorial_wrappers(orig_words[-1].text)

    all_cores = [_split_editorial_wrappers(w.text)[1] for w in orig_words]
    is_all_upper = all(
        c.isupper() and len(c) > 1 for c in all_cores if any(ch.isalpha() for ch in c)
    )
    first_was_cap = bool(first_core and first_core[0].isupper())

    cleaned_new: list[str] = []
    for idx, rt in enumerate(new_raw_tokens):
        _, core_rt, _ = _split_editorial_wrappers(rt.strip())
        tok = core_rt or rt.strip()
        low = tok.lower()
        if is_all_upper:
            tok = tok.upper()
        elif low == "i" or low.startswith("i'"):
            tok = "I" + low[1:]
        elif idx == 0 and (first_was_cap or is_line_start):
            tok = low[0].upper() + low[1:] if low else low
        else:
            tok = low
        cleaned_new.append(tok)

    cleaned_new[0] = f"{lead_wrap}{cleaned_new[0]}"
    cleaned_new[-1] = f"{cleaned_new[-1]}{trail_wrap}"

    t_start = orig_words[0].start
    t_end = orig_words[-1].end
    template = orig_words[0]
    m = len(cleaned_new)

    if m == len(orig_words):
        return [
            orig_words[k].model_copy(
                update={
                    "text": cleaned_new[k],
                    "provenance": "asr_ctc_mondegreen_reconciler",
                }
            )
            for k in range(m)
        ]

    out_words: list[Word] = []
    if (
        t_start is not None
        and t_end is not None
        and round(float(t_end), 3) > round(float(t_start), 3)
    ):
        s0 = round(float(t_start), 3)
        e_end = round(float(t_end), 3)
        dur = e_end - s0
        min_step = (
            0.02 if dur >= 0.03 * m - 1e-9 else max(0.001, math.floor((dur / m) * 1000.0) / 1000.0)
        )
        weights = [max(1, len(_latin_alpha_key(t))) for t in cleaned_new]
        tot_w = float(sum(weights))
        acc = 0.0
        prev_we = s0
        for k, txt_k in enumerate(cleaned_new):
            rem_after = m - 1 - k
            max_ws = round(e_end - min_step * (rem_after + 1), 3)
            raw_ws = round(s0 + dur * (acc / tot_w), 3)
            ws = round(min(max_ws, max(prev_we, raw_ws)), 3)
            acc += weights[k]
            if k == m - 1:
                we = e_end
            else:
                max_we = round(e_end - min_step * rem_after, 3)
                raw_we = round(s0 + dur * (acc / tot_w), 3)
                we = round(min(max_we, max(round(ws + min_step, 3), raw_we)), 3)
            prev_we = we
            out_words.append(
                template.model_copy(
                    update={
                        "text": txt_k,
                        "start": ws,
                        "end": we,
                        "curve": None,
                        "provenance": "asr_ctc_mondegreen_reconciler",
                    }
                )
            )
    else:
        for txt_k in cleaned_new:
            out_words.append(
                template.model_copy(
                    update={
                        "text": txt_k,
                        "curve": None,
                        "provenance": "asr_ctc_mondegreen_reconciler",
                    }
                )
            )
    return out_words


def audit_lyric_discrepancies_with_asr_ctc(
    lines: list[Line],
    profile: Any,
    asr_doc: dict[str, Any] | None,
    *,
    apply_high_confidence_repairs: bool = False,
    min_review_ctc_llr: float = 2.80,
    min_auto_repair_ctc_llr: float = 6.50,
) -> LyricDiscrepancyAuditResult:
    """Audit timed `lines` against `Cohere Verbatim ASR` + `Wav2Vec2 CTC` forced-alignment LLR.

    Strictly domain-decoupled (`AGENTS.md` §4): token comparison and CTC scoring never inspect
    editorial punctuation, parentheses, `role`, or `audio_route`, and opt-in `auto_repair`
    re-wraps original punctuation/casing/role/audio_route/acoustic_lane identically.
    """
    raw_ctc_map: dict[str, list[float]] | None = getattr(profile, "ctc_char_log_posteriors", None)
    if not lines or profile is None or not raw_ctc_map or not asr_doc:
        return LyricDiscrepancyAuditResult(
            lines=[ln.model_copy(deep=True) for ln in lines],
            suggestions=(),
            repaired_count=0,
        )

    F = _safe_finite_float(getattr(profile, "frame_s", None), 0.0)
    raw_eff_aud = getattr(profile, "eff_db", None)
    n_eff_aud = len(raw_eff_aud) if raw_eff_aud is not None else 0
    max_ctc_len = max((len(v) for v in raw_ctc_map.values() if v is not None), default=0)
    ctc_map = _sanitize_ctc_map(raw_ctc_map, target_nf=max(n_eff_aud, max_ctc_len))
    n_f = len(next(iter(ctc_map.values()), [])) if ctc_map else 0
    if F <= 0.0 or n_f < 10 or ctc_map is None:
        return LyricDiscrepancyAuditResult(
            lines=[ln.model_copy(deep=True) for ln in lines],
            suggestions=(),
            repaired_count=0,
        )

    raw_chunks = list(asr_doc.get("chunks") or [])
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if raw_chunks else []
    if not clean_chunks:
        return LyricDiscrepancyAuditResult(
            lines=[ln.model_copy(deep=True) for ln in lines],
            suggestions=(),
            repaired_count=0,
        )

    out_lines: list[Line] = []
    suggestions: list[LyricDiscrepancySuggestion] = []
    repaired_count = 0

    for li, ln in enumerate(lines):
        # Select monotonic primary-lane word indices using ONLY explicit acoustic_lane & timestamps
        # (never inspecting role, audio_route, or editorial parentheses!)
        mono_orig_indices: list[int] = []
        prev_e = -1.0
        for wi, w in enumerate(ln.words):
            if getattr(w, "acoustic_lane", None) == 1:
                continue
            if w.start is None or w.end is None:
                continue
            ws, we = float(w.start), float(w.end)
            if not (math.isfinite(ws) and math.isfinite(we)) or we <= ws:
                continue
            if ws < prev_e - 0.15:
                break
            mono_orig_indices.append(wi)
            prev_e = max(prev_e, we)

        if len(mono_orig_indices) < 3:
            out_lines.append(ln.model_copy(deep=True))
            continue

        mono_words = [ln.words[wi] for wi in mono_orig_indices]
        ls0 = float(mono_words[0].start)  # type: ignore[arg-type]
        le1 = float(mono_words[-1].end)  # type: ignore[arg-type]

        line_ch = [
            ch
            for ch in clean_chunks
            if ch.get("start") is not None
            and ch.get("end") is not None
            and ls0 - 0.18 <= 0.5 * (float(ch["start"]) + float(ch["end"])) <= le1 + 0.18
            and _unicode_discrepancy_token_key(str(ch.get("text", "")))
        ]
        if len(line_ch) < 3:
            out_lines.append(ln.model_copy(deep=True))
            continue

        lrc_keys = [_unicode_discrepancy_token_key(w.text) for w in mono_words]
        asr_keys = [_unicode_discrepancy_token_key(str(c["text"])) for c in line_ch]
        opcodes = difflib.SequenceMatcher(a=lrc_keys, b=asr_keys, autojunk=False).get_opcodes()

        pending_word_edits: list[tuple[int, int, list[Word]]] = []

        for oi, (tag, i1, i2, j1, j2) in enumerate(opcodes):
            if tag == "equal":
                continue
            n_lrc = i2 - i1
            n_asr = j2 - j1
            if n_lrc > 2 or n_asr > 2 or (n_lrc == 0 and n_asr == 0):
                continue

            left_eq = (
                (opcodes[oi - 1][2] - opcodes[oi - 1][1])
                if (oi > 0 and opcodes[oi - 1][0] == "equal")
                else 0
            )
            right_eq = (
                (opcodes[oi + 1][2] - opcodes[oi + 1][1])
                if (oi + 1 < len(opcodes) and opcodes[oi + 1][0] == "equal")
                else 0
            )
            # Require strictly interior anchored context on both sides
            if left_eq < 1 or right_eq < 1 or (left_eq + right_eq) < 3:
                continue

            lrc_sub_keys = lrc_keys[i1:i2]
            asr_sub_keys = asr_keys[j1:j2]
            right_key = lrc_keys[i2] if i2 < len(lrc_keys) else ""
            is_blk, blk_tag = _classify_style_or_coda_blacklist(
                lrc_sub_keys, asr_sub_keys, right_key
            )
            if is_blk:
                continue

            lw = mono_words[i1 - 1]
            rw = mono_words[i2]
            lc = line_ch[j1 - 1]
            rc = line_ch[j2]
            if (
                abs(float(lw.end) - float(lc["end"])) > 1.80  # type: ignore[arg-type]
                or abs(float(rw.start) - float(rc["start"])) > 1.80  # type: ignore[arg-type]
            ):
                continue

            # 1. Context per-character normalized Graves CTC LLR over [lc.start - 0.04, rc.end + 0.04]
            fa_c = max(0, min(n_f - 2, int(round((float(lc["start"]) - 0.04) / F))))
            fb_c = max(fa_c + 2, min(n_f, int(round((float(rc["end"]) + 0.04) / F)) + 1))
            lc_chars = [
                ch
                for w in mono_words[i1 - 1 : i2 + 1]
                for ch in _latin_alpha_key(w.text)
                if ch in ctc_map
            ]
            ac_chars = [
                ch
                for c in line_ch[j1 - 1 : j2 + 1]
                for ch in _latin_alpha_key(str(c["text"]))
                if ch in ctc_map
            ]
            if not lc_chars or not ac_chars:
                continue

            sc_lc = _ctc_span_score_for_chars(lc_chars, fa_c, fb_c, ctc_map)
            sc_ac = _ctc_span_score_for_chars(ac_chars, fa_c, fb_c, ctc_map)
            ctx_llr = 2.5 * (math.log(max(1e-6, sc_ac)) - math.log(max(1e-6, sc_lc)))

            # 2. Tight disputed sub-span per-character CTC LLR + symmetric unique-character peaks
            t_s0 = (
                min(float(lc["end"]), float(line_ch[j1]["start"])) if j1 < j2 else float(lc["end"])
            ) - 0.05
            t_s1 = (
                max(float(rc["start"]), float(line_ch[j2 - 1]["end"]))
                if j1 < j2
                else float(rc["start"])
            ) + 0.05
            fa_s = max(0, min(n_f - 2, int(round(t_s0 / F))))
            fb_s = max(fa_s + 2, min(n_f, int(round(t_s1 / F)) + 1))

            ls_chars = [ch for t in lrc_sub_keys for ch in _latin_alpha_key(t) if ch in ctc_map]
            as_chars = [ch for t in asr_sub_keys for ch in _latin_alpha_key(t) if ch in ctc_map]
            is_sub = bool(ls_chars and as_chars)
            sub_llr = 0.0
            if is_sub:
                sc_ls = _ctc_span_score_for_chars(ls_chars, fa_s, fb_s, ctc_map)
                sc_as = _ctc_span_score_for_chars(as_chars, fa_s, fb_s, ctc_map)
                sub_llr = 2.5 * (math.log(max(1e-6, sc_as)) - math.log(max(1e-6, sc_ls)))

            u_lrc = sorted(set(ls_chars) - set(as_chars))
            u_asr = sorted(set(as_chars) - set(ls_chars))
            pk_lrc = (
                float(
                    np.mean(
                        [
                            np.exp(np.clip(np.max(np.asarray(ctc_map[c][fa_s:fb_s])), -14.0, 0.0))
                            for c in u_lrc
                        ]
                    )
                )
                if u_lrc
                else 0.0
            )
            pk_asr = (
                float(
                    np.mean(
                        [
                            np.exp(np.clip(np.max(np.asarray(ctc_map[c][fa_s:fb_s])), -14.0, 0.0))
                            for c in u_asr
                        ]
                    )
                )
                if u_asr
                else 0.0
            )
            lp_lrc = (
                float(
                    np.mean(
                        [
                            np.clip(np.max(np.asarray(ctc_map[c][fa_s:fb_s])), -10.0, 0.0)
                            for c in u_lrc
                        ]
                    )
                )
                if u_lrc
                else 0.0
            )

            if blk_tag == "im_before_finite_verb":
                # Grammatical typo "I'm <finite_verb>" -> "I <finite_verb>" when 'm' is acoustically absent
                ctc_llr = (
                    0.75 * ctx_llr
                    + 0.45 * max(0.0, sub_llr)
                    + 0.25 * max(0.0, -3.0 - lp_lrc)
                    + 1.35 * max(0.0, 1.0 - 10.0 * pk_lrc)
                )
            elif u_asr and u_lrc:
                ctc_llr = 0.55 * ctx_llr + 0.45 * sub_llr + 1.50 * (pk_asr - pk_lrc)
            elif u_lrc and not u_asr:
                ctc_llr = 0.65 * ctx_llr - 2.00 * pk_lrc
            else:
                ctc_llr = 0.65 * ctx_llr + 1.50 * pk_asr

            # Fail-closed against any non-finite LLR or character posterior peak (`[Fix S4-1]`)
            if not (
                math.isfinite(ctx_llr)
                and math.isfinite(sub_llr)
                and math.isfinite(pk_lrc)
                and math.isfinite(pk_asr)
                and math.isfinite(lp_lrc)
                and math.isfinite(ctc_llr)
            ):
                continue

            # Require strong acoustic absence of replaced LRC characters (`pk_lrc <= 0.12`)
            if ctc_llr < min_review_ctc_llr or (u_lrc and pk_lrc > 0.12):
                continue

            orig_start_wi = (
                mono_orig_indices[i1] if i1 < len(mono_orig_indices) else mono_orig_indices[-1]
            )
            orig_end_wi = (
                (mono_orig_indices[i2 - 1] + 1)
                if (i2 > i1 and i2 - 1 < len(mono_orig_indices))
                else orig_start_wi
            )
            orig_slice = ln.words[orig_start_wi:orig_end_wi]
            split_span_ok = True
            if n_asr > len(orig_slice):
                ts_a = orig_slice[0].start if orig_slice else None
                ts_b = orig_slice[-1].end if orig_slice else None
                if (
                    ts_a is None
                    or ts_b is None
                    or (round(float(ts_b), 3) - round(float(ts_a), 3)) < 0.03 * n_asr - 1e-9
                ):
                    split_span_ok = False

            # High-confidence auto_repair tier: strictly non-empty substitution (never auto-delete
            # or auto-insert tokens, and never auto-mutate "I'm" coda cases), requiring decisive
            # agreement across combined LLR, context LLR, sub-span LLR, unique-character peaks,
            # and sufficient word span duration (`>= 0.03 * m`) whenever splitting 1 -> 2 tokens.
            is_auto = (
                is_sub
                and split_span_ok
                and blk_tag != "im_before_finite_verb"
                and ctc_llr >= min_auto_repair_ctc_llr
                and ctx_llr >= 2.20
                and sub_llr >= 4.00
                and pk_lrc <= 0.05
                and pk_asr >= 0.45
            )
            tier = "auto_repair" if is_auto else "review_only"

            # Only apply contiguous slice replacements cleanly
            can_apply = (
                bool(apply_high_confidence_repairs)
                and is_auto
                and n_lrc >= 1
                and n_asr >= 1
                and (orig_end_wi - orig_start_wi) == n_lrc
            )

            lrc_disp = " ".join(
                _split_editorial_wrappers(mono_words[w].text)[1] or mono_words[w].text
                for w in range(i1, i2)
            )
            asr_raw_toks = [str(line_ch[c]["text"]).strip() for c in range(j1, j2)]
            asr_disp = " ".join(_split_editorial_wrappers(t)[1] or t for t in asr_raw_toks)

            sp_s = (
                float(mono_words[i1].start)  # type: ignore[arg-type]
                if i1 < i2
                else round(max(0.0, t_s0 + 0.05), 3)
            )
            sp_e = (
                float(mono_words[i2 - 1].end)  # type: ignore[arg-type]
                if i1 < i2
                else round(max(sp_s + 0.04, t_s1 - 0.05), 3)
            )

            if can_apply:
                rep_words = _apply_casing_and_wrappers(
                    ln.words[orig_start_wi:orig_end_wi],
                    asr_raw_toks,
                    is_line_start=(orig_start_wi == 0),
                )
                pending_word_edits.append((orig_start_wi, orig_end_wi, rep_words))
                repaired_count += 1

            suggestions.append(
                LyricDiscrepancySuggestion(
                    line_index=li,
                    word_start_index=orig_start_wi,
                    word_end_index=orig_end_wi,
                    start_s=round(sp_s, 3),
                    end_s=round(sp_e, 3),
                    lrc_text=lrc_disp,
                    asr_text=asr_disp,
                    ctc_llr=round(ctc_llr, 3),
                    context_ctc_llr=round(ctx_llr, 3),
                    subspan_ctc_llr=round(sub_llr, 3),
                    lrc_unique_char_peak=round(pk_lrc, 4),
                    asr_unique_char_peak=round(pk_asr, 4),
                    confidence_tier=tier,
                    applied=can_apply,
                )
            )

        if pending_word_edits:
            new_words = [w.model_copy(deep=True) for w in ln.words]
            for ws_i, we_i, rep_w in reversed(pending_word_edits):
                new_words[ws_i:we_i] = rep_w
            out_lines.append(ln.model_copy(update={"words": new_words}, deep=True))
        else:
            out_lines.append(ln.model_copy(deep=True))

    return LyricDiscrepancyAuditResult(
        lines=out_lines,
        suggestions=tuple(suggestions),
        repaired_count=repaired_count,
    )
